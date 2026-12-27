"""Compare two transistor netlists without relying on names (layout versus schematic)."""
from __future__ import annotations

from collections import Counter, defaultdict

import networkx as nx


def _colours(devs, fixed, rounds):
    """Weisfeiler-Lehman colours for nets and devices. Source and drain are interchangeable."""
    nets = {n for _, g, s, d in devs for n in (g, s, d)}
    col = {n: fixed.get(n, "net") for n in nets}
    dev = [t for t, *_ in devs]
    for _ in range(rounds):
        dev = [hash((t, col[g], tuple(sorted((hash(col[s]), hash(col[d])))))) for t, g, s, d in devs]
        att = defaultdict(list)
        for c, (_, g, s, d) in zip(dev, devs):
            att[g].append(("g", c))
            att[s].append(("c", c))
            att[d].append(("c", c))
        col = {n: fixed[n] if n in fixed else hash((col[n], tuple(sorted((k, hash(c)) for k, c in att[n])))) for n in nets}
    return dev, col


def similarity(a, b, *, fixed_a=None, fixed_b=None, rounds=3):
    """Share of devices whose surroundings up to ``rounds`` steps are the same in both."""
    ca, cb = (Counter(_colours(v, f or {}, rounds)[0]) for v, f in ((a, fixed_a), (b, fixed_b)))
    m = sum((ca & cb).values())
    return dict(matched=m, extra=len(a) - m, missing=len(b) - m, precision=m / max(len(a), 1), recall=m / max(len(b), 1))


def _graph(devs, fixed):
    g = nx.MultiGraph()
    for i, (t, gate, s, d) in enumerate(devs):
        g.add_node(("t", i), c=t)
        for role, n in (("g", gate), ("c", s), ("c", d)):
            g.add_node(("n", n), c=fixed.get(n, "net"))
            g.add_edge(("t", i), ("n", n), r=role)
    return g


def isomorphic(a, b, *, fixed_a=None, fixed_b=None):
    """Exact match: a net mapping {name in a: name in b}, or None."""
    fa, fb = fixed_a or {}, fixed_b or {}
    if len(a) != len(b):
        return None
    for r in (2, 6):
        if Counter(_colours(a, fa, r)[0]) != Counter(_colours(b, fb, r)[0]):
            return None
    ga, gb = _graph(a, fa), _graph(b, fb)
    m = nx.isomorphism.MultiGraphMatcher(ga, gb, node_match=lambda x, y: x["c"] == y["c"],
                                         edge_match=lambda x, y: Counter(e["r"] for e in x.values()) == Counter(e["r"] for e in y.values()))
    return {k[1]: v[1] for k, v in m.mapping.items() if k[0] == "n"} if m.is_isomorphic() else None


def reduce_parallel(devs):
    """Parallel transistors with equal terminals act as one."""
    seen = {}
    for t, g, s, d in devs:
        seen.setdefault((t, g, frozenset((s, d))), (t, g, s, d))
    return list(seen.values())


def from_design(d):
    """Netlist and rail colours of an extracted design."""
    devs = [(t.type, t.gate, t.source, t.drain) for t in d.transistors]
    return devs, {k: v for k, v in ((d.vdd, "vdd"), (d.gnd, "gnd")) if k is not None}


RAILS = {"vdd": "vdd", "gnd": "gnd"}
